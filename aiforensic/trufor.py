# -*- coding: utf-8 -*-
"""
trufor_runner.py —— TruFor 推理封装（CPU 友好，模型只加载一次）

TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization (CVPR 2023)
权重与源码版权归 GRIP-UNINA，仅限非商业研究用途。

用法：
    python trufor_runner.py 图片...        # 批量跑并打印结果
    from aiforensic.trufor import predict   # 拿到 (score, map)
"""

import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from .config import MAX_SIDE as SIZE_LIMIT
from .config import TRUFOR_SRC, TRUFOR_WEIGHTS

SRC = str(TRUFOR_SRC)
WEIGHTS = str(TRUFOR_WEIGHTS)   # 长边超过 SIZE_LIMIT 就缩小再推理，CPU 上省时间

if SRC not in sys.path:
    sys.path.insert(0, SRC)

_model = None


def _build():
    """构建模型（按需、只做一次）"""
    global _model
    if _model is not None:
        return _model

    if not os.path.isfile(WEIGHTS):
        raise FileNotFoundError(f"找不到权重: {WEIGHTS}")

    from config import _C as config
    config.defrost()
    config.merge_from_file(os.path.join(SRC, "trufor.yaml"))
    config.freeze()

    from models.cmx.builder_np_conf import myEncoderDecoder as confcmx
    model = confcmx(cfg=config)

    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    _model = model
    return model


def predict(rgb, size_limit=None):
    """
    rgb: HxWx3 uint8 (RGB)
    返回 dict(score=整图篡改概率, map=HxW float32 像素级篡改概率, seconds=耗时)
    score 越大越像被篡改；map 与输入同尺寸

    size_limit 传 None 时用模块级的 SIZE_LIMIT。注意别把默认值写成
    size_limit=SIZE_LIMIT —— 默认参数在函数定义时就绑定了，外面改
    trufor_runner.SIZE_LIMIT 不会生效。
    """
    if size_limit is None:
        size_limit = SIZE_LIMIT
    t0 = time.time()
    model = _build()

    h0, w0 = rgb.shape[:2]
    s = min(1.0, size_limit / max(h0, w0))
    if s < 1.0:
        import cv2
        rgb = cv2.resize(rgb, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)

    h, w = rgb.shape[:2]
    # 补齐到 32 的倍数，推理后裁回
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")

    x = torch.tensor(rgb.transpose(2, 0, 1).copy(), dtype=torch.float).unsqueeze(0) / 256.0

    with torch.no_grad():
        pred, conf, det, npp = model(x)
        score = float(torch.sigmoid(det).item()) if det is not None else float("nan")
        m = F.softmax(pred, dim=1)[0, 1].numpy().astype(np.float32)

    m = m[:h, :w]
    if s < 1.0:
        import cv2
        m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return {"score": score, "map": m, "seconds": time.time() - t0}


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    from PIL import Image
    for p in argv[1:]:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        r = predict(rgb)
        m = r["map"]
        print(f"{os.path.basename(p):24s} score={r['score']:.4f} "
              f"map>0.5 占比={float((m > 0.5).mean()):6.2%} "
              f"p99={np.percentile(m, 99):.3f}  {r['seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
