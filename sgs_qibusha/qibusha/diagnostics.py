"""四个页签共用的故障编号、排查说明和本地记录。"""

from datetime import datetime
import json
import os
from pathlib import Path
import re
from threading import Lock


MUMU_SETTINGS = "MuMu 多开管理器 → 对应设备的齿轮 → 设备设置 → 其他 → 应用保活 → 关。"
MUMU_RETRY = "保存后重新打开所选 MuMu 设备，再打开目标三国杀客户端的阿超钓鱼界面。"
HELP = {
    "SGS-101": ("目标设备或渠道未确认", "助手 → 顶部「模拟器」「客户端」。雷电和 MuMu 同时运行时，请指定目标模拟器，打开游戏，再点「刷新设备」。若同类模拟器有多个实例，先只运行目标实例。"),
    "SGS-102": ("目标客户端离开前台", "切回本次绑定的三国杀客户端并重新开始。暂停期间避免切换安卓应用。"),
    "SGS-103": ("ADB 或快照连接中断", "检查模拟器是否在线。重开对应设备，再回助手点「刷新设备」。"),
    "SGS-104": ("系统提交内存不足", "Windows → 任务管理器 → 性能 → 内存。释放内存后重试；如需重启模拟器，先确认已离开对局。"),
    "SGS-105": ("画面未就绪或截取失败", "还原模拟器窗口并打开目标玩法，确认画面完整、已载入并使用横屏。在兼容取图模式下保持游戏窗口可见。"),
    "SGS-106": ("另一项任务占用设备", "停止助手正在运行的任务，等顶部状态显示空闲后再试。"),
    "SGS-107": ("登录、断线或顶号", "回到所选模拟器，在三国杀内确认当前账号并恢复连接，再启动任务。"),
    "SGS-108": ("账号与当前体检档案不一致", "日常 → 体检账号。核对遮盖后的玩家 ID 与渠道后再运行。"),
    "SGS-109": ("客户端或模拟器启动失败", "打开对应模拟器，确认目标渠道已安装并可手动进入游戏。回助手刷新设备。"),
    "SGS-201": ("MuMu 应用保活未能确认关闭", MUMU_SETTINGS + MUMU_RETRY),
    "SGS-202": ("MuMu 钓鱼时退回安卓桌面", MUMU_SETTINGS + MUMU_RETRY + "若开关已关闭，检查游戏是否闪退。"),
    "SGS-301": ("未确认当前玩法或操作条件", "对照当前页面和该步骤详情，关闭遮挡画面的弹窗。若页面正确，请回报关卡、步骤和截图。"),
    "SGS-302": ("关卡列表未扫描完", "回到七步杀关卡列表并检查网络。重新开始，或在关卡总览选择需要核对的一关。"),
    "SGS-303": ("游戏设置核对未完成", "三国杀 → 设置，检查当前页面和弹窗；回助手查看本次记录后再试。"),
    "SGS-401": ("助手模块启动失败或意外退出", "点击「重新加载页签」。若再次退出，请在「故障排查」复制错误详情。"),
    "SGS-402": ("本地文件或记录无法读取", "确认助手目录以及 Windows 本地应用数据可访问、剩余空间足够，然后重试。"),
    "SGS-900": ("未归类的运行异常", "复制错误详情，附同一时刻的游戏截图和复现步骤反馈。"),
}

_CODE = re.compile(r"^\[(SGS-\d{3})\]")
_LOG_LOCK = Lock()


def diagnostic_log():
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return local / "SanguoshaAssistant" / "diagnostics.jsonl"


def diagnose(error, *, mode, emulator="", code=None, step=None):
    detail = str(error).strip() or type(error).__name__
    kind = type(error).__name__
    low = detail.lower()
    if declared := _CODE.match(detail):
        chosen = declared[1]
        first = detail.splitlines()[0]
        detail = first.partition(" · ")[2] or first[declared.end():].strip()
        code = code or chosen
    if code is None:
        if mode == "钓鱼" and ("app.lawnchair" in low or "com.android.launcher" in low) and (
            emulator == "MuMu" or "mumu" in low
        ):
            code = "SGS-202"
        elif kind == "HostMemoryPressure" or any(s in detail for s in ("提交内存", "内存不足", "低内存")):
            code = "SGS-104"
        elif any(s in detail for s in ("账号已切换", "重新体检", "玩家 ID")):
            code = "SGS-108"
        elif kind == "LoginRequired" or any(s in detail for s in ("顶号", "掉线", "断线", "登录", "重新连接")):
            code = "SGS-107"
        elif any(s in detail for s in ("前台已切换", "前台客户端", "未进入前台", "客户端已切换")):
            code = "SGS-102"
        elif any(s in detail for s in ("其他任务正在运行", "已在运行", "占用操作互斥")):
            code = "SGS-106"
        elif kind == "DeviceTransportError" or any(s in low for s in ("adb", "offline", "已离线", "transport", "取帧失败", "窗口与助手选中的雷电实例不一致")):
            code = "SGS-103"
        elif any(s in detail for s in ("未安装", "启动入口", "安装目录", "请指定模拟器", "指定客户端", "打开目标客户端", "实例有多个")):
            code = "SGS-101"
        elif any(s in detail for s in ("启动", "未找到雷电", "未找到MuMu")):
            code = "SGS-109"
        elif any(s in detail for s in ("模块", "执行器", "发布包", "子进程")):
            code = "SGS-401"
        elif kind in ("PermissionError", "FileNotFoundError") or any(s in low for s in ("数据库", "database", "无法读取文件")):
            code = "SGS-402"
        elif any(s in detail for s in ("截图", "捕获", "分辨率", "窗口最小化", "画面未恢复")):
            code = "SGS-105"
        elif any(s in detail for s in ("核对设置", "个性化设置", "设置未")):
            code = "SGS-303"
        elif kind in ("ScreenTimeout", "ReplayError") or any(s in detail for s in ("等待超时", "未确认", "画面未", "识别不到")):
            code = "SGS-301"
        else:
            code = "SGS-900"
    if code not in HELP:
        code = "SGS-900"
    title, action = HELP[code]
    # 故障文件无需存账号 ID 或验证码。ADB 端口、关号和退出码保留用于排查。
    detail = re.sub(r"(?i)((?:玩家\s*ID|验证码|密码|token|password)\s*[:：=]?\s*)[\w.+/-]{4,}", r"\1[已遮盖]", detail)
    return {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "code": code,
            "mode": mode, "emulator": emulator, "step": step, "title": title, "error_type": kind,
            "detail": detail[:900], "action": action}


def format_diagnostic(item):
    return f"[{item['code']}] {item['title']} · {item['detail']}\n排查方法  {item['action']}"


def record_diagnostic(item):
    path = diagnostic_log()
    try:
        with _LOG_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(item, ensure_ascii=False) + "\n")
    except OSError:
        return False
    return True
