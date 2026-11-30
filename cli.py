#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
cli.py —— 仓库根目录的便捷入口

未安装时直接 `python cli.py 图片.jpg` 即可；装了（pip install -e .）之后
也可以用 `aiforensic 图片.jpg`，两者等价。

真正的实现在 aiforensic/cli.py。
"""

import sys

from aiforensic.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv))
