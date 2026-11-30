#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
cli.py —— 命令行入口

用法
----
    python cli.py 图片.jpg                      # 单张，报告写到 runs/forensic_report.html
    python cli.py 目录/*.jpg -o 报告.html        # 多张，指定输出
    python cli.py 图.jpg --no-hf                # 跳过学习型检测器（只跑统计特征 + TruFor）
    python cli.py 图.jpg --no-tf                # 跳过 TruFor（不定位，快很多）
    python cli.py --info                        # 打印当前生效的配置
    python cli.py --check                       # 检查数据/权重/解释器是否就位

退出码
------
    0  正常
    1  参数错误或全部图片分析失败
"""

import sys

from . import config
from .pipeline import main as run_pipeline


def parse(argv):
    """把命令行拆成 (图片列表, 选项)。只做最薄的解析，其余交给 pipeline。"""
    images, opts = [], []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("-o", "--out") and i + 1 < len(argv):
            opts += [a, argv[i + 1]]
            i += 2
            continue
        if a in ("--no-hf", "--no-ai", "--no-tf", "--no-trufor"):
            opts.append(a)
            i += 1
            continue
        if a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        images.append(a)
        i += 1
    return images, opts


def main(argv):
    if "--info" in argv:
        print(config.describe())
        return 0

    if "--check" in argv:
        miss = config.missing()
        print(config.describe())
        print()
        if miss:
            print("缺少以下依赖，相关功能会被自动跳过：")
            for name, path in miss:
                print("  ✗ %-14s %s" % (name, path))
            return 1
        print("依赖齐备。")
        return 0

    images, opts = parse(argv)
    if not images:
        print(__doc__)
        return 1

    return run_pipeline(["cli"] + images + opts)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
