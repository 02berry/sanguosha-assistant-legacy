"""将当前回放状态发布为供界面轮询的轻量 JSON 快照。"""

from __future__ import annotations

import base64
import json
import time
from uuid import uuid4
from copy import deepcopy
from datetime import datetime
from io import BytesIO
from pathlib import Path

from PIL import Image


def _timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class LiveRun:
    """每个运行目录由一个运行进程写入，界面可随时读取最近状态。"""

    def __init__(self, directory: Path, *, report_directory: Path | None = None):
        self.directory = Path(directory)
        self._path = self.directory / "live.json"
        self._scratch = self.directory / ".live.tmp"
        self._started = time.monotonic()
        self._last_publish = float("-inf")
        self._step_index = None
        self._live = {
            "schema": 1,
            "run_id": uuid4().hex,
            "phase": "running",
            "message": "",
            "stage": None,
            "title": "",
            "stage_revision": 0,
            "start_index": 1,
            "actions": [],
            "steps": {},
            "frame": None,
            "frame_index": None,
            "frame_time": None,
            "updated_at": None,
        }
        if report_directory is not None:
            self._live["report_directory"] = str(report_directory.resolve())
        self._publish()

    def stage(self, number, title, actions, start_index=1):
        self._step_index = None
        self._live.update(
            phase="running",
            message=f"第{number}关 · {title}",
            stage=number,
            title=title,
            stage_revision=self._live["stage_revision"] + 1,
            start_index=start_index,
            actions=deepcopy(list(actions)),
            steps={},
            frame=None,
            frame_index=None,
            frame_time=None,
        )
        self._publish()

    def step(self, event):
        index = event.get("index")
        actions = self._live["actions"]
        if type(index) is not int or not self._live["start_index"] <= index <= len(actions):
            return
        new_step = index != self._step_index
        if new_step:
            self._step_index = index
            if self._live["phase"] == "running":
                # 进入下一步时清除上一条诊断，同一步内保留 notify 发布的提示。
                message = f"第{index}步"
                if label := actions[index - 1].get("label"):
                    message += f" · {label}"
                self._live["message"] = message
        key = str(index)
        previous = self._live["steps"].get(key)
        current = {name: value for name, value in event.items() if name != "frame"}
        still_waiting = previous and previous.get("state") == current.get("state") == "waiting"
        self._live["steps"][key] = {**previous, **current} if still_waiting else current
        image_updated = self._set_frame(event.get("frame"), index)
        # 只合并短时间内重复的等候事件。点击、跳过、超时和新截图即刻落盘。
        if new_step or not still_waiting or image_updated or time.monotonic() - self._last_publish >= 0.15:
            self._publish()

    def frame(self, image, *, index=None):
        """发布胜利或中断画面，不需要附带步骤状态。"""
        if self._set_frame(image, index):
            self._publish()

    def status(self, message):
        self._live["message"] = message
        self._publish()

    def progress(self, progress):
        self._live["progress"] = dict(progress)
        self._publish()

    def finish(self, phase, message):
        self._live.update(phase=phase, message=message)
        self._publish()

    def _set_frame(self, image, index):
        if image is None:
            return False
        try:
            ratio = min(640 / image.width, 360 / image.height, 1)
            size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
            thumbnail = image.resize(size, Image.Resampling.BILINEAR, reducing_gap=2.0)
            if thumbnail.mode != "RGB":
                thumbnail = thumbnail.convert("RGB")
            with BytesIO() as buffer:
                thumbnail.save(buffer, "JPEG", quality=72)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return False
        self._live.update(frame=encoded, frame_index=index, frame_time=_timestamp())
        return True

    def _publish(self):
        self._live["updated_at"] = _timestamp()
        self._live["elapsed_seconds"] = round(time.monotonic() - self._started, 3)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            content = json.dumps(self._live, ensure_ascii=False, separators=(",", ":"))
            self._scratch.write_text(content, encoding="utf-8")
            try:
                self._scratch.replace(self._path)
            except PermissionError:
                # Windows 读取端可能短暂占用文件，只留一次很短的重试。
                time.sleep(0.005)
                self._scratch.replace(self._path)
            self._last_publish = time.monotonic()
        except (OSError, TypeError, ValueError):
            # 界面文件偶尔不可写时，保留设备流程和下一次发布机会。
            try:
                self._scratch.unlink(missing_ok=True)
            except OSError:
                pass
