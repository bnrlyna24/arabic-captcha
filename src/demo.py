"""Launch the Arabic Adversarial Text CAPTCHA interface.

Kept compatible with `python 03_CODE/src/demo.py` and `%run ../src/demo.py`.
"""
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import paths  # noqa: F401, E402
from app import build_interface  # noqa: E402

demo = build_interface()

if __name__ == "__main__":
    demo.launch()
