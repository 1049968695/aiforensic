# -*- coding: utf-8 -*-
"""
fuse_ai.py —— 学习型 AI 检测的融合打分（运行时与评测共用同一份代码）

两个预训练模型：
  ateeqq = SigLIP  标签 ai/hum，召回高但会冤枉真实照片（微信 31.7%、手机 33.3%）
  swin   = Swin-T  标签 artificial/human，保守（手机 0%、微信 7.3%）但漏检多
  swinv2 = SwinV2  标签 artificial/real，单模型最强（AUC 0.961、召回 85%、
           coco 误报 10% 但微信和手机都是 0%）

融合方式选**几何均值**（概率相乘再开方）。理由来自实测，不是拍脑袋：
  · 单个模型的判定都太极端（SigLIP 输出常见 0.999 / 0.001），算术平均等于被它绑架
  · 「取大」把任一模型的误报直接继承过来（微信误报 36.6%）
  · 「取小」太保守（AI 检出只剩 55.3%）
  · 几何均值要求每个模型都觉得像 AI，但不像"取小"那样被单点塌陷拖死
  · 三模型（ateeqq+swin+swinv2）实测 93.3% 召回 / AUC 0.981 / 最坏误报 6.7%

注意：本模块需要 transformers，必须用另一套解释器：
  <带 transformers 的 Python 解释器>，由环境变量 AIFORENSIC_HF_PY 指定，
  默认取本机 WorkBuddy 自带的 envs/default（见 aiforensic/config.py）
"""

import json
import os
import sys

from . import hf_detector as hf_ai
from .config import MODELS, THRESHOLD

# 关掉 transformers 的加载日志和进度条，否则 --serve 模式下
# stdout 会被它们污染，父进程解析 JSON 会失败。
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    from transformers.utils import logging as _tflog
    _tflog.set_verbosity_error()
    _tflog.disable_progress_bar()
except Exception:
    pass

# 阈值与模型清单在 config.py 里标定，改之前先跑 scripts/eval_fusion.py


def score(path):
    ps = {}
    for m in MODELS:
        try:
            ps[m] = hf_ai.score(path, m)
        except Exception:
            ps[m] = float("nan")
    vals = [v for v in ps.values() if v == v]
    if not vals:
        return {"ok": False, "reason": "模型不可用", "p_ai": None}
    if len(vals) == 1:
        fused = vals[0]
    else:
        # 几何均值；概率先夹到 [1e-6, 1] 避免 log(0)
        prod = 1.0
        for v in vals:
            prod *= max(v, 1e-6)
        fused = prod ** (1.0 / len(vals))
    return {"ok": True, "p_ai": float(fused),
            "p_siglip": ps.get("ateeqq"), "p_swin": ps.get("swin")}


def serve():
    """
    常驻模式：从 stdin 逐行读图片路径，往 stdout 打一行 JSON，立刻 flush。

    为什么值得单独做：两个模型合计 686MB，加载一次约 8 秒。
    一图一进程的话，10 张图就白烧 80 秒。父进程（aiforensic）复用这个进程后，
    只有第一张图付加载成本。
    """
    for line in sys.stdin:
        p = line.strip()
        if not p:
            continue
        if p == "__quit__":
            break
        try:
            r = score(p)
            r["file"] = os.path.basename(p)
        except Exception as e:
            r = {"ok": False, "reason": str(e)[:120], "p_ai": None, "file": p}
        sys.stdout.write(json.dumps(r, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


def main(argv):
    if "--serve" in argv:
        return serve()
    if len(argv) < 2:
        print(__doc__)
        return 1
    as_json = "--json" in argv
    files = [a for a in argv[1:] if not a.startswith("--")]
    out = []
    for p in files:
        r = score(p)
        r["file"] = os.path.basename(p)
        out.append(r)
        if not as_json:
            if r["ok"]:
                print("%-44s 融合=%.4f  siglip=%.4f  swin=%.4f"
                      % (r["file"][:44], r["p_ai"], r["p_siglip"], r["p_swin"]))
            else:
                print("%-44s 失败: %s" % (r["file"][:44], r.get("reason")))
    if as_json:
        print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
