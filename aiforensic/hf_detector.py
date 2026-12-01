# -*- coding: utf-8 -*-
"""
hf_ai.py —— 学习型 AI 图检测器（本地加载，不走 HF 缓存）

必须用这个解释器跑（需要 transformers）：
  <带 transformers 的 Python 解释器>，由环境变量 AIFORENSIC_HF_PY 指定，
  默认取本机 WorkBuddy 自带的 envs/default（见 aiforensic/config.py）

设计要点：
  1. 模型文件已经用 vendor/dl_hf.py 下到 vendor/hf/<repo>/，
     这里用本地路径加载，并把 HF_HOME 也指向工作区内，
     双保险避免 transformers 去碰 C:/Users/<user>/.cache（会被安全策略拦）。
  2. 强制离线模式，防止它偷偷联网去校验版本。
  3. 两个模型都支持，用法：python hf_ai.py --model ateeqq 图片...
"""

import os
import sys
import json

from .config import HF_CACHE, HF_MODELS

HF_ROOT = str(HF_MODELS)

# 必须在 import transformers 之前设好
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
from PIL import Image

MODELS = {
    "ateeqq": "Ateeqq__ai-vs-human-image-detector",
    "swin": "umm-maybe__AI-image-detector",
    "sdxl": "Organika__sdxl-detector",
    "aiornot": "Nahrawy__AIorNot",
    "swinv2": "haywoodsloan__ai-image-detector-deploy",
}

_cache = {}


def load(name):
    if name in _cache:
        return _cache[name]
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    d = os.path.join(HF_ROOT, MODELS[name])
    if not os.path.isdir(d):
        raise FileNotFoundError("模型没下载: %s（先跑 vendor/dl_hf.py）" % d)

    proc = AutoImageProcessor.from_pretrained(d, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(
        d, local_files_only=True)
    model.eval()

    # 从 config 里读出哪个标签代表 AI
    id2 = model.config.id2label
    ai_idx = None
    for k, v in id2.items():
        if str(v).lower() in ("ai", "artificial", "fake", "synthetic", "generated"):
            ai_idx = int(k)
    if ai_idx is None:
        ai_idx = 0
    _cache[name] = (proc, model, ai_idx, id2)
    return _cache[name]


@torch.no_grad()
def score(path, name="ateeqq", tta=False):
    """返回 P(AI)。tta=True 时做原图 + 中心裁切两路平均。"""
    proc, model, ai_idx, _ = load(name)
    im = Image.open(path).convert("RGB")

    views = [im]
    if tta:
        w, h = im.size
        s = min(w, h)
        views.append(im.crop(((w - s) // 2, (h - s) // 2,
                              (w + s) // 2, (h + s) // 2)))

    ps = []
    for v in views:
        x = proc(images=v, return_tensors="pt")["pixel_values"]
        logits = model(pixel_values=x).logits
        p = torch.softmax(logits, dim=-1)[0, ai_idx].item()
        ps.append(p)
    return float(np.mean(ps))


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    name = "ateeqq"
    if argv[1] == "--model":
        name = argv[2]
        argv = [argv[0]] + argv[3:]
    for p in argv[1:]:
        try:
            print("%-46s P(AI)=%.4f" % (os.path.basename(p)[:46], score(p, name)))
        except Exception as e:
            print("%-46s 出错 %s" % (os.path.basename(p)[:46], e))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
