# -*- coding: utf-8 -*-
"""
_bootstrap.py —— 让 scripts/ 下的脚本能导入仓库内的包

直接用 `python scripts/xxx.py` 运行时，sys.path[0] 是 scripts/ 目录，
找不到仓库根下的 aiforensic 包。每个脚本第一行 `import _bootstrap` 即可解决，
不需要 pip install，也不需要设置 PYTHONPATH。

若确实要装成包，仓库根有 pyproject.toml，`pip install -e .` 之后
就不必再 import 这个文件。
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
