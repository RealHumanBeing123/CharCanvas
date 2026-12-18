"""Where CharCanvas keeps its small files (the crash log)."""
import os
import sys
from pathlib import Path


def app_home() -> Path:
    """Set CHARCANVAS_HOME to move it."""
    env = os.environ.get("CHARCANVAS_HOME")
    if env:
        p = Path(env)
    elif sys.platform.startswith("win"):
        p = Path(os.environ.get("APPDATA", str(Path.home()))) / "CharCanvas"
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "CharCanvas"
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "CharCanvas"
    p.mkdir(parents=True, exist_ok=True)
    return p
