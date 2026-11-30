# -*- coding: utf-8 -*-
"""
record_demo.py —— 跑一遍真实现场，把 stdout 与结构化结果原样录下来

视频里的每一行字、每一张图都必须来自这里，不能手写。

产出（全部落在 runs/demo/）：
    check.txt      cli.py --check 的真实输出
    run.txt        cli.py 分析三张图的真实 stdout
    data.json      结构化结果（分数、判词、原始指标）
    img_*.png      从报告里解出来的原图 / TruFor 热图 / 叠加图

用法：
    python scripts/record_demo.py
"""

import _bootstrap  # noqa: F401  把仓库根加入 sys.path

import json
import subprocess
import sys
import time
from pathlib import Path

from aiforensic.config import AIART, COCOGLIDE, REPO, RUNS

PY = sys.executable  # 用当前解释器，避免硬编码路径与环境错配
OUT = RUNS / "demo"
CLI = REPO / "cli.py"

# 叙事顺序：真照片 → 被局部重绘的真照片 → AI 生成
FILES = [
    (COCOGLIDE["real"] / "51309.png", "real"),
    (COCOGLIDE["fake"] / "129113.png", "fake"),
    (AIART / "zjgkiTBuW5pPg4P7rV8u_4x.jpg", "aiart"),
]


def run_cli(args, timeout=900):
    t0 = time.time()
    p = subprocess.run([PY, str(CLI)] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout,
                       cwd=str(REPO))
    dt = time.time() - t0
    print("  $ cli.py %s   -> 退出码 %d，%.1fs" % (" ".join(args), p.returncode, dt))
    # stdout 与 stderr 分开存：stderr 里有 torch 的弃用警告，
    # 那是第三方库的噪音，不该出现在演示画面上。
    return p.returncode, (p.stdout or ""), (p.stderr or ""), dt


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"python": PY, "files": [], "total_seconds": 0.0}

    # ---------------- 1. 环境体检（进视频的第一段）
    print("[1/3] 环境体检")
    rc, txt, err, dt = run_cli(["--check"])
    (OUT / "check.txt").write_text(txt, encoding="utf-8", newline="\n")
    (OUT / "check.stderr.txt").write_text(err, encoding="utf-8", newline="\n")
    meta["check_rc"] = rc

    # ---------------- 2. 命令行真跑一遍（终端画面上的文字来自这里）
    print("[2/3] 命令行分析三张图")
    paths = [str(p) for p, _ in FILES if p.exists()]
    missing = [str(p) for p, _ in FILES if not p.exists()]
    if missing:
        raise SystemExit("缺图，先跑 tools/ 下的下载脚本：\n  " + "\n  ".join(missing))
    rc, txt, err, dt = run_cli(paths + ["-o", str(RUNS / "demo_report.html")])
    (OUT / "run.txt").write_text(txt, encoding="utf-8", newline="\n")
    (OUT / "run.stderr.txt").write_text(err, encoding="utf-8", newline="\n")
    meta["run_rc"] = rc
    meta["total_seconds"] = dt

    # ---------------- 3. 结构化结果 + 报告里的图（排版时要用）
    print("[3/3] 逐个取结构化结果与定位图")
    from aiforensic.pipeline import analyze

    import base64
    import cv2
    import numpy as np

    rows = []
    for p, tag in FILES:
        t0 = time.time()
        r = analyze(str(p))
        sec = time.time() - t0
        print("  %-6s %-34s 痕迹=%3d 篡改=%3d  TruFor=%s  学习型=%s"
              % (tag, p.name,
                 r["ai"], r["tp"],
                 ("%.3f" % r["tf"]["score"]) if r["tf"] else "关",
                 ("%.0f%%" % (r["hf"]["p_ai"] * 100))
                 if r.get("hf") and r["hf"].get("p_ai") is not None else "关"))

        # 把报告里内嵌的 base64 图落地，供视频排版直接使用
        for key in ("orig", "tf", "tfmap", "ela", "noise"):
            uri = (r.get("imgs") or {}).get(key)
            if not uri or "," not in uri:
                continue
            raw = base64.b64decode(uri.split(",", 1)[1])
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                cv2.imwrite(str(OUT / ("img_%s_%s.png" % (tag, key))), img)

        rows.append({
            "tag": tag, "name": p.name, "size": r["size"], "format": r["format"],
            "ai": r["ai"], "tp": r["tp"], "v_ai": r["v_ai"], "v_tp": r["v_tp"],
            "v_hf": r["v_hf"],
            "tf": r["tf"], "hf": (r["hf"] or {}).get("p_ai"),
            "raw": r["raw"], "seconds": round(sec, 2),
            "ai_why": r["ai_why"], "twhy": r["twhy"],
        })
        meta["files"].append(rows[-1])
        del r

    (OUT / "data.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
        newline="\n")
    print("\n产出目录:", OUT)


if __name__ == "__main__":
    main()
