# -*- coding: utf-8 -*-
"""
config.py —— 全项目唯一的配置出口

设计原则
--------
1. **代码与数据分离**：仓库里只有代码和文档，模型权重（2.6 GB）、数据集
   （约 160 MB）、评测输出（数百 MB）一律不进版本库。
2. **路径只在这里拼**：其它模块一律 `from .config import ...`，不再各自
   `os.path.join(os.path.dirname(__file__), "vendor", ...)`。
3. **可被环境变量覆盖**：换机器、换数据盘、换 Python 解释器都不用改代码。

环境变量
--------
    AIFORENSIC_DATA     数据根目录，其下应有 vendor/ 和 samples/
                        默认 = 仓库目录的上一级
    AIFORENSIC_RUNS     输出目录，默认 = <仓库>/runs
    AIFORENSIC_HF_PY    带 transformers 的解释器（学习型检测器用），
                        默认 = 本机 WorkBuddy 自带的 default 环境

为什么需要两个解释器
--------------------
TruFor 依赖 timm，学习型检测器依赖 transformers，两者在部分版本上装不到
同一个环境，所以用子进程隔离：主进程用 timm 环境，融合打分跑在 transformers
环境里（见 aiforensic/fusion.py 的 --serve 常驻模式）。
"""

import os
from pathlib import Path

# ------------------------------------------------------------------ 路径

PKG_DIR = Path(__file__).resolve().parent          # <repo>/aiforensic
REPO = PKG_DIR.parent                              # <repo>
PROJECT_ROOT = REPO.parent                         # 仓库上一级（通常是数据所在处）

DATA = Path(os.environ.get("AIFORENSIC_DATA", PROJECT_ROOT)).expanduser().resolve()
RUNS = Path(os.environ.get("AIFORENSIC_RUNS", REPO / "runs")).expanduser().resolve()

VENDOR = DATA / "vendor"
SAMPLES = DATA / "samples"

# 第三方代码与权重
TRUFOR_SRC = VENDOR / "TruFor" / "test_docker" / "src"
TRUFOR_WEIGHTS = VENDOR / "weights" / "trufor.pth.tar"
HF_MODELS = VENDOR / "hf"            # 已下载的 HuggingFace 模型目录
HF_CACHE = VENDOR / "hf_cache"       # tokenizer / 配置缓存

# 数据集
COCOGLIDE = {
    "real": VENDOR / "CocoGlide" / "real",
    "fake": VENDOR / "CocoGlide" / "fake",
    "mask": VENDOR / "CocoGlide" / "mask",
}
AIART = VENDOR / "AIArt"
EVAL_SET = SAMPLES / "eval"          # 分类子目录结构，目录名即类别

# ------------------------------------------------------------------ 解释器

HF_PY = os.environ.get(
    "AIFORENSIC_HF_PY",
    os.path.expanduser(
        "~/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
    ),
)

# ------------------------------------------------------------------ 模型与判定

#: 参与几何均值融合的检测器（顺序不影响结果，乘法可交换）
MODELS = ("ateeqq", "swin", "swinv2")

#: 默认工作点：在这个阈值上，320 张验证集给出 86.7% 召回 / 2.5% 最坏误报
THRESHOLD = 0.10

#: 阈值标定结果（由 scripts/eval_fusion.py 产出，仓库自带一份，开箱可用）
CALIB = REPO / "configs" / "ai_fuse.json"

#: 分级门槛（高于该值即落入该档）
TIERS = {"very_likely": 0.50, "likely": 0.20}

#: 命令行预设，对应四种使用场景
PRESETS = {"激进": 0.05, "标准": 0.10, "保守": 0.20, "极保守": 0.50}

#: 篡改判定的统计阈值（27 维信号特征打分，0–50）
FORGERY_SCORE_THR = 28

#: 大图长边上限；超过则缩小后再推理（TruFor 在原生尺度表现最好，
#: 所以只在图像过大时为控制耗时缩小，不主动放大）
MAX_SIDE = 1400

# ------------------------------------------------------------------ 工具


def ensure_dirs():
    """确保输出目录存在。"""
    RUNS.mkdir(parents=True, exist_ok=True)


def describe():
    """返回一份人类可读的配置快照，供 `cli.py --info` 与排错使用。"""
    rows = [
        ("仓库", REPO),
        ("数据根", DATA),
        ("  数据集 CocoGlide", COCOGLIDE["real"].parent),
        ("  数据集 AIArt", AIART),
        ("  评测集", EVAL_SET),
        ("  权重 TruFor", TRUFOR_WEIGHTS),
        ("  模型缓存", HF_MODELS),
        ("输出", RUNS),
        ("学习型解释器", HF_PY),
        ("融合模型", " + ".join(MODELS)),
        ("默认阈值", THRESHOLD),
    ]
    return "\n".join("%-16s %s" % (k, v) for k, v in rows)


def missing():
    """返回缺失的关键路径清单，空列表表示就绪。"""
    need = [
        ("TruFor 源码", TRUFOR_SRC),
        ("TruFor 权重", TRUFOR_WEIGHTS),
        ("模型缓存", HF_MODELS),
        ("学习型解释器", Path(HF_PY)),
    ]
    return [(name, p) for name, p in need if not Path(p).exists()]
