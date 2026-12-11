"""为定向成熟号核对当前地图、雷电连接和本地账本的归属。"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import os
from pathlib import Path
from uuid import uuid4

from capture import TargetMismatch


_active = ContextVar("farm_target_profile", default=None)


def scoped_path(default):
    folder = _active.get()
    return Path(default) if folder is None else folder / Path(default).name


@contextmanager
def use_profile(profile):
    token = _active.set(profile.folder if profile is not None else None)
    try:
        yield
    finally:
        _active.reset(token)


@dataclass
class FarmAccountProfile:
    account: str | None = None
    folder: Path | None = None
    fields: set = field(default_factory=set)
    registered: bool = False

    def bind_run(self, target):
        """游戏地图没有不可变账号 ID，仅把经营数据关联到本次运行，重连复用。"""
        if self.folder is not None:
            return
        self.account = f"run-{uuid4().hex}"
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        self.folder = local / "SanguoshaTuntian" / "runs" / f"ld{target.index}-{target.package}" / self.account


def region_visible(session, atlas, region, view):
    from farm_field_layout import spacing
    from farm_round_scan import scan_patch

    reading = scan_patch(atlas, session.last_frame, view, region.plots,
                         spacing=spacing(), large_plots=region.large_plots)
    real = set(reading.empty) | set(reading.ready_sites) | set(reading.growing_sites)
    # 投影落点本身不算证据，必须在多行、多列实际看见裸土或作物。
    return (not reading.ground_conflict and len(real) >= min(6, len(region.plots))
            and len({x for x, _ in real}) >= 3 and len({y for _, y in real}) >= 3)


def verify_orchard(session, atlas, view):
    from farm_orchard_grid import FIELD_WORLD_CENTER, pose, read

    corners = {(0, 0), (0, 4), (4, 0), (4, 4)}
    seen = set()

    def covers_grid():
        return len(seen) >= 13 and len({row for row, _ in seen}) == len({col for _, col in seen}) == 5

    def read_sites(current):
        camera = pose(session.last_frame, atlas) if current.screen == "map" else None
        if camera is None:
            return {}
        sites, states = read(session.last_frame, camera)
        seen.update(states)
        return sites

    def move(world):
        return atlas.goto(world, view, max_steps=7, tolerance=45,
                          allow_route=lambda pos, point, gesture, recovery: pos is not None and not recovery)

    try:
        view = move(FIELD_WORLD_CENTER)
        sites = read_sites(view)
        for corner in sorted(corners - seen):
            if covers_grid():
                break
            if corner in seen:
                continue
            if not sites or atlas.transform is None:
                break
            world, = atlas.to_world((sites[corner],))
            view = move(world)
            sites = read_sites(view)
    except RuntimeError as error:
        raise TargetMismatch(f"无法核对本账号果园位置，已停止。{error}") from error
    if not covers_grid():
        rows = len({row for row, _ in seen})
        columns = len({col for _, col in seen})
        raise TargetMismatch(f"果园五行五列的位置未核实。已见 {len(seen)} 格，分布在 {rows} 行、{columns} 列，已停止。")


def verify_mature_map(emulator, stop, log, target):
    from farm_field_layout import FieldAtlas, four_field_regions
    from farm_logic import FarmSession

    if target.profile is None:
        target.profile = FarmAccountProfile()
    profile = target.profile
    session = FarmSession(emulator, stop, log, bootstrapping=True)
    session.telemetry_enabled = False
    session.four_field_layout = True
    view = session.inspect()
    if view.screen != "map":
        raise TargetMismatch("定向成熟号需要在可辨认的屯田主地图上核对账号和田位。")
    profile.bind_run(target)
    emulator.account_profile = profile
    if profile.registered:
        return profile
    log("正在按地图地标核对四片田和五行五列果园。")
    regions = four_field_regions()
    atlas = FieldAtlas(session, four_fields=True)
    for region in regions:
        if region_visible(session, atlas, region, view):
            profile.fields.add(region.key)
    for region in regions:
        if region.key in profile.fields:
            continue
        if atlas.locate(session.last_frame) is None:
            raise TargetMismatch("当前镜头没有识别出四田地标。请把视角移到田块及河岸或围栏后重试。")
        try:
            view = atlas.goto(region.world, view, tolerance=48, max_steps=7,
                              accept=lambda now: region_visible(session, atlas, region, now),
                              allow_route=lambda pose, point, gesture, recovery: pose is not None and not recovery)
        except RuntimeError as error:
            raise TargetMismatch(f"无法核对{region.name}的田位，已停止。{error}") from error
        if not region_visible(session, atlas, region, view):
            raise TargetMismatch(f"{region.name}的地块与登记布局未能对应，已停止。")
        profile.fields.add(region.key)
    verify_orchard(session, atlas, view)
    profile.registered = True
    log(f"四片田和果园的位置已核实。本次经营记录目录 {profile.folder}")
    return profile
