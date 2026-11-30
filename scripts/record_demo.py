# -*- coding: utf-8 -*-
"""
capture_demo.py —— 跑一遍真实现场，把 stdout 原样录下来

视频里的每一行字都必须来自这里，不能手写。
"""

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
import subprocess
import sys
import time
import os

PY = r"C:\Users\Administrator\.workbuddy\binaries\python\versions\3.13.12\python.exe"
FILES = [
    str(AIART / "zjgkiTBuW5pPg4P7rV8u_4x.jpg"),
    str(COCOGLIDE["real"] / "51309.png"),
    str(COCOGLIDE["fake"] / "129113.png"),
    r"G:\微信处理过的图片\微信图片_20261130114158_484_50.jpg",
]
OUT = str(RUNS / "demo_report.html")


def main():
    cmd = [PY, "aiforensic.py"] + FILES + ["-o", OUT]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    dt = time.time() - t0
    txt = (p.stdout or "") + (p.stderr or "")
    with open(RUNS / "demo_run.txt", "w", encoding="utf-8") as f:
        f.write(txt)
    print("退出码", p.returncode, "耗时 %.1fs" % dt)
    print("---- stdout ----")
    print(p.stdout)
    print("---- stderr 尾部 ----")
    print((p.stderr or "")[-600:])


if __name__ == "__main__":
    main()
