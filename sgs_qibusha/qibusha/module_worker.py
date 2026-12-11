"""在钓鱼或屯田原有 Python 环境中运行执行器，通过标准流与总助手通信。"""

import argparse
import json
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic


def run_fishing(stop, emit, options):
    from catches import prepare_catch_recognition
    from fishing import run
    from grounds import GROUND_NAMES

    ground = options.pop("ground")
    if ground and ground not in GROUND_NAMES:
        raise ValueError(f"未知钓场 {ground}")
    prepare_catch_recognition()
    run(stop, emit, ground=ground, **options)


def run_farm(stop, emit, options):
    from farm_app import make_target, run_job

    binding = options.pop("binding")
    target = make_target(binding["index"], binding["package"], options.pop("backend"))
    mature_layout = options.pop("mature_layout", False)
    target.verify_layout = target.verify_layout and mature_layout
    next_preview = 0.0

    def preview(data):
        nonlocal next_preview
        if monotonic() < next_preview:
            return
        next_preview = monotonic() + 1
        emit("preview", data)

    run_job(stop, lambda line: emit("log", line), cycles=None, auto_entry=True, background_run=True,
            target=target, preview=preview, counts=lambda h, s: emit("counts", [h, s]),
            pass_states=lambda rows: emit("passes", rows), **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fishing", "farm"))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))

    if args.probe:
        if args.mode == "fishing":
            from fishing import run
            from grounds import GROUND_NAMES
            print(json.dumps({"engine": run.__module__, "grounds": GROUND_NAMES}, ensure_ascii=False))
        else:
            from farm_app import SERVICES, run_job
            print(json.dumps({"engine": run_job.__module__, "services": SERVICES}, ensure_ascii=False))
        return 0

    options = json.loads(sys.stdin.buffer.raw.readline())
    # 先载入原生视觉库，再启动监听标准输入的线程。
    if args.mode == "fishing":
        import fishing
    else:
        import farm_app

    stop = Event()
    lock = Lock()

    def emit(kind, value):
        with lock:
            print(json.dumps([kind, value], ensure_ascii=False), flush=True)

    def read_stop():
        # 直接读管道，避免解释器退出时仍有后台线程持有 Python 缓冲区的锁。
        try:
            os.read(sys.stdin.fileno(), 128)
        except OSError:
            pass
        finally:
            stop.set()

    Thread(target=read_stop, daemon=True).start()
    try:
        emit("ready", None)
        run = run_fishing if args.mode == "fishing" else run_farm
        if not stop.is_set():
            run(stop, emit, options)
        return 0
    except Exception as error:
        emit("error", str(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
