from __future__ import annotations

from pathlib import Path
import sys
from threading import Lock


RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "AlphaPulse"


def background_args(root: Path) -> list[str]:
    return [str(root / ".venv" / "Scripts" / "pythonw.exe"), str(root / "run.py"), "--background"]


def startup_command(root: Path) -> str:
    pythonw, script, mode = background_args(root)
    return f'"{pythonw}" "{script}" {mode}'


class StartupConflict(ValueError):
    pass


class WindowsStartup:
    def __init__(self, root: Path, registry=None) -> None:
        self.root = root.resolve()
        self.command = startup_command(self.root)
        if registry is None and sys.platform == "win32":
            import winreg

            registry = winreg
        self.registry = registry
        self.lock = Lock()

    @property
    def available(self) -> bool:
        return (self.registry is not None and len(self.command) <= 260
                and all(Path(path).is_file() for path in background_args(self.root)[:2]))

    def _read(self) -> str | None:
        registry = self.registry
        try:
            with registry.OpenKey(registry.HKEY_CURRENT_USER, RUN_KEY, 0, registry.KEY_QUERY_VALUE) as key:
                value, _ = registry.QueryValueEx(key, RUN_VALUE)
                return value
        except FileNotFoundError:
            return None

    def status(self) -> dict:
        if not self.available:
            return {"available": False, "enabled": False, "conflict": False}
        with self.lock:
            value = self._read()
            return {"available": True, "enabled": value == self.command,
                    "conflict": value is not None and value != self.command}

    def set_enabled(self, enabled: bool) -> None:
        if not self.available:
            raise OSError("Windows startup is unavailable for this installation")
        registry = self.registry
        with self.lock:
            current = self._read()
            if current is not None and current != self.command:
                raise StartupConflict("A different AlphaPulse installation owns the startup entry.")
            if enabled and current is None:
                with registry.CreateKeyEx(registry.HKEY_CURRENT_USER, RUN_KEY, 0, registry.KEY_SET_VALUE) as key:
                    registry.SetValueEx(key, RUN_VALUE, 0, registry.REG_SZ, self.command)
            if not enabled and current == self.command:
                with registry.OpenKey(registry.HKEY_CURRENT_USER, RUN_KEY, 0, registry.KEY_SET_VALUE) as key:
                    registry.DeleteValue(key, RUN_VALUE)
