# -*- coding: utf-8 -*-
"""
兼容层：旧脚本写的是 `import fsig`，实现已经迁到 aiforensic/features.py。

放在这里是为了让 legacy/ 里的代码保持原样，不改 import 语句也能跑。
"""

import _bootstrap  # noqa: F401

from aiforensic.features import KEYS, extract  # noqa: F401
