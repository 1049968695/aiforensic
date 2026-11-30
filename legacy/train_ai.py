# -*- coding: utf-8 -*-
"""
兼容层：旧脚本写的是 `import train_ai`，实现现在叫 train_classifier.py。

`import *` 会把 SAFE / LEAKY / LOGY / auc / fit_logreg 等模块级名字一并带过来，
subsets.py 与 confound_test.py 依赖的正是这些。
"""

import _bootstrap  # noqa: F401

from train_classifier import *  # noqa: F401,F403
