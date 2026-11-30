# -*- coding: utf-8 -*-
"""让 pytest 能 import 到仓库内的包（不依赖 pip install）。"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
