# -*- coding: utf-8 -*-
"""
aiforensic —— 图像取证工具

判别一张图「是不是 AI 生成的」「有没有被改过」「改在哪儿」。

四层流水线
----------
    L0  hf_detector   三个开源检测器 → 几何均值，判断整幅来源
    L1  features      26 维信号特征（频谱/噪声/压缩/通道），提供可核对证据
    L2  trufor        像素级篡改分割，输出概率图与定位掩码
    L3  pipeline      复制-移动块匹配

对外接口
--------
    from aiforensic import analyze, render
    r = analyze("photo.jpg")        # 返回一个 dict，含四层全部中间结果
    render([r], "report.html")      # 生成自包含 HTML 报告

命令行见仓库根的 cli.py。
"""

from .config import (  # noqa: F401
    DATA,
    MODELS,
    PRESETS,
    REPO,
    RUNS,
    THRESHOLD,
    TIERS,
    describe,
    missing,
)

__version__ = "1.0.0"
__all__ = [
    "analyze",
    "render",
    "describe",
    "missing",
    "MODELS",
    "THRESHOLD",
    "TIERS",
    "PRESETS",
]


def analyze(*args, **kwargs):
    """分析一张图片，返回四层结果。首次调用会加载 TruFor 模型。"""
    from .pipeline import analyze as _impl

    return _impl(*args, **kwargs)


def render(*args, **kwargs):
    """把 analyze 的结果渲染成 HTML 报告。"""
    from .pipeline import render as _impl

    return _impl(*args, **kwargs)
