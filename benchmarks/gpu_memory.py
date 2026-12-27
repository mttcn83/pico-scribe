"""Read Windows' process-level dedicated VRAM usage, including driver overhead."""

import ctypes as c
import os


class Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("status", c.c_uint32), ("value", c.c_int64)]


class Dedicated:
    def __init__(self, pid=None):
        self.lib = c.WinDLL("pdh.dll")
        self.handle = c.c_void_p()
        self.counter = c.c_void_p()
        self.pid = f"pid_{pid if pid is not None else os.getpid()}_"
        rc = self.lib.PdhOpenQueryW(None, 0, c.byref(self.handle))
        if rc:
            raise OSError(f"PdhOpenQueryW {rc}")
        rc = self.lib.PdhAddEnglishCounterW(
            self.handle,
            r"\GPU Process Memory(*)\Dedicated Usage",
            0,
            c.byref(self.counter),
        )
        if rc:
            raise OSError(f"PdhAddEnglishCounterW {rc}")

    def read(self):
        if self.lib.PdhCollectQueryData(self.handle):
            return None
        n = c.c_uint32()
        count = c.c_uint32()
        args = (self.counter, 0x400, c.byref(n), c.byref(count))
        self.lib.PdhGetFormattedCounterArrayW(*args, None)
        if not n.value:
            return None
        buf = c.create_string_buffer(n.value)
        if self.lib.PdhGetFormattedCounterArrayW(*args, buf):
            return None
        items = c.cast(buf, c.POINTER(Item))
        values = [
            items[i].value
            for i in range(count.value)
            if items[i].status in (0, 1) and items[i].name.startswith(self.pid)
        ]
        return sum(values) if values else None

    def close(self):
        self.lib.PdhCloseQuery(self.handle)
