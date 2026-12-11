"""捕捉屯田助手的 Windows F8、F9 快捷键，过滤长按重复。"""

import ctypes
from ctypes import wintypes as wt


VK_F8, VK_F9 = 0x77, 0x78


class DesktopShortcuts:
    """只处理 F8 和 F9 的按下、松开，避免长按触发多次。"""

    def __init__(self, emit, allowed=None, consume=None):
        self.emit = emit
        self.allowed = allowed
        self.consume = consume
        self.held: set[int] = set()
        self.consumed: set[int] = set()
        self.handle = None

    def edge(self, key: int, down: bool, modified: bool = False) -> bool:
        if not down:
            self.held.discard(key)
            if key in self.consumed:
                self.consumed.remove(key)
                return True
            return False
        if key in self.held:
            return key in self.consumed
        self.held.add(key)
        if modified or (self.allowed is not None and not self.allowed(key)):
            return False
        self.emit("hotkey", key)
        if self.consume is not None and not self.consume(key):
            return False
        self.consumed.add(key)
        return True

    def install(self) -> bool:
        from capture import _signature

        user = ctypes.WinDLL("user32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        result = ctypes.c_ssize_t
        hook_callback = ctypes.WINFUNCTYPE(result, ctypes.c_int, wt.WPARAM, wt.LPARAM)
        call_next = _signature(user, "CallNextHookEx", result, wt.HHOOK, ctypes.c_int, wt.WPARAM, wt.LPARAM)
        key_state = _signature(user, "GetAsyncKeyState", ctypes.c_short, ctypes.c_int)
        self._unhook = _signature(user, "UnhookWindowsHookEx", wt.BOOL, wt.HHOOK)

        @hook_callback
        def callback(code, message, data):
            if code == 0 and message in (0x100, 0x101, 0x104, 0x105):
                key = ctypes.cast(data, ctypes.POINTER(wt.DWORD))[0]
                if key in (VK_F8, VK_F9):
                    down = message in (0x100, 0x104)
                    modified = down and any(key_state(mod) & 0x8000 for mod in (0x10, 0x11, 0x12, 0x5B, 0x5C))
                    if self.edge(key, down, modified):
                        return 1
            return call_next(self.handle, code, message, data)

        self._callback = callback
        module_handle = _signature(kernel, "GetModuleHandleW", wt.HMODULE, wt.LPCWSTR)(None)
        # 沿用钓鱼助手验证过的按键处理，两个助手使用不同的功能键。
        install = _signature(user, "SetWindowsHookExW", wt.HHOOK, ctypes.c_int, hook_callback, wt.HINSTANCE, wt.DWORD)
        self.handle = install(13, self._callback, module_handle, 0)  # WH_KEYBOARD_LL
        return bool(self.handle)

    def close(self) -> None:
        if self.handle:
            self._unhook(self.handle)
            self.handle = None

