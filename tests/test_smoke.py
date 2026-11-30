# -*- coding: utf-8 -*-
"""
冒烟测试 —— 只验证「装错了没有」「配置对不对」「特征维度还对不对」

刻意不加载任何模型权重：这些测试要能在没数据、没权重的机器上秒过，
这样别人 clone 下来第一件事就能确认代码本身是好的。

跑法：
    pip install pytest
    pytest tests/ -v
"""

import numpy as np
import pytest
from PIL import Image

from aiforensic import config, features


@pytest.fixture
def noise_img(tmp_path):
    """随机噪声图 —— 用来验通道与数值有效性，不验检测能力。"""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    p = tmp_path / "noise.png"
    Image.fromarray(arr).save(p)
    return str(p)


@pytest.fixture
def smooth_img(tmp_path):
    """平滑渐变图 —— 用来验证不会因为高频为零而算出 inf / nan。"""
    g = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
    arr = np.stack([g, g, g], axis=-1)
    p = tmp_path / "smooth.png"
    Image.fromarray(arr).save(p)
    return str(p)


def test_feature_keys_count():
    """特征维度是整个评测链条的契约，改动必须同步更新文档与模型。"""
    assert len(features.KEYS) == 26
    assert len(set(features.KEYS)) == 26, "特征名有重复"


def test_extract_returns_all_keys(noise_img):
    f = features.extract(noise_img)
    assert set(f) == set(features.KEYS)


def test_extract_values_finite(noise_img, smooth_img):
    for p in (noise_img, smooth_img):
        f = features.extract(p)
        bad = {k: v for k, v in f.items() if not np.isfinite(v)}
        assert not bad, "这些特征算出了 inf/nan: %s" % bad


def test_config_threshold_sane():
    assert 0.0 < config.THRESHOLD < 1.0
    assert set(config.TIERS) == {"very_likely", "likely"}
    assert config.TIERS["very_likely"] > config.TIERS["likely"] > config.THRESHOLD


def test_config_presets_ordered():
    vals = [config.PRESETS[k] for k in ("激进", "标准", "保守", "极保守")]
    assert vals == sorted(vals), "预设阈值应当从松到紧单调递增"
    assert config.PRESETS["标准"] == config.THRESHOLD


def test_config_paths_are_absolute():
    assert config.REPO.is_absolute()
    assert config.DATA.is_absolute()
    assert config.RUNS.is_absolute()


def test_missing_returns_list():
    """没有数据时应当返回清单而不是抛异常。"""
    assert isinstance(config.missing(), list)
