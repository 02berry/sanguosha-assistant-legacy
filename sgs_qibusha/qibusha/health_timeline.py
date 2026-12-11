"""显示账号权益的近 30 天时间线和七步杀完成比例。"""

from datetime import date, datetime, timedelta, timezone
import tkinter as tk

from .daily import game_date


class HealthTimeline(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, height=153, background="#FFFFFF", highlightthickness=0)
        self.profile = {}
        self.bind("<Configure>", lambda _event: self.draw())

    def update_profile(self, profile):
        self.profile = profile
        self.draw()

    def draw(self):
        self.delete("all")
        width = self.winfo_width()
        if width < 360:
            return
        font = ("Microsoft YaHei UI", 9)
        ink = "#394D66"
        if not self.profile:
            self.create_text(10, 19, text="体检后显示周月卡有效期、钓鱼档期和七步杀进度。", anchor="w", fill=ink, font=font)
            return
        left, right = 89, width - 190
        span = right - left
        today = game_date()
        self.create_text(left, 11, text="今天", anchor="w", fill=ink, font=font)
        for day in (7, 14, 21, 30):
            x = left + span * day / 30
            self.create_text(x, 11, text=f"+{day} 天", anchor="e" if day == 30 else "center", fill=ink, font=font)
            self.create_line(x, 21, x, 130, fill="#ECEFF4")
        rows = []
        for prefix, key in (("", "passes"), ("屯田", "farm_passes")):
            for kind, label in (("month", "月卡"), ("week", "周卡")):
                info = self.profile.get(key, {}).get(kind, {})
                end = date.fromisoformat(info["expires_on"]) if info.get("expires_on") else None
                if info.get("safe_until"):
                    end = datetime.fromtimestamp(info["safe_until"], timezone(timedelta(hours=8))).date()
                rows.append((f"{prefix}{label}", today, end, "未开通" if info.get("status") == "inactive" else "待核对"))
        fishing = self.profile.get("fish_period") or {}
        start = date.fromisoformat(fishing["from"]) if fishing.get("from") else today
        end = date.fromisoformat(fishing["through"]) if fishing.get("through") else None
        rows.append(("钓鱼档期", start, end, "待核对"))
        for index, (label, start, end, detail) in enumerate(rows):
            y = 34 + 20 * index
            self.create_text(8, y, text=label, anchor="w", fill=ink, font=font)
            self.create_rectangle(left, y - 5, right, y + 5, fill="#EEF1F5", outline="")
            if end:
                remaining = (end - today).days
                first = max(0, (start - today).days)
                last = min(30, remaining + 1)
                if first < last:
                    self.create_rectangle(left + first * span / 30, y - 5, left + last * span / 30, y + 5,
                                          fill="#D17DA5" if label == "钓鱼档期" else "#5F8CB9", outline="")
                detail = f"{end:%Y-%m-%d} · {'剩余 ' + str(remaining) + ' 天' if remaining > 0 else ('今天到期' if remaining == 0 else '已结束')}"
            self.create_text(right + 8, y, text=detail, anchor="w", fill=ink, font=font)
        seven = self.profile.get("seven") or {}
        done, total = seven.get("cleared", 0), seven.get("total", 0)
        self.create_text(8, 138, text="七步杀", anchor="w", fill=ink, font=font)
        self.create_rectangle(left, 133, right, 143, fill="#EEF1F5", outline="")
        if total:
            self.create_rectangle(left, 133, left + span * min(1, done / total), 143, fill="#5F9887", outline="")
        self.create_text(right + 8, 138, text=f"{done}/{total} 关" if total else "待核对", anchor="w", fill=ink, font=font)
