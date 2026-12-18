import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["CHARCANVAS_HOME"] = tempfile.mkdtemp(prefix="cc_home_")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
