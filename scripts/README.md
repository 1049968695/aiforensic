# scripts/ —— 评测与工具

## 评测

| 脚本 | 作用 | 产出 | 需要 |
| :-- | :-- | :-- | :-- |
| `eval_ai_models.py` | 多模型横评 + 融合组合搜索 | `runs/eval_models.csv` | transformers |
| `eval_single_models.py` | 单模型逐张打分（融合的输入） | `runs/eval_hf.csv` | transformers |
| `eval_fusion.py` | 几何均值融合 + 阈值标定 | `runs/ai_fuse.json` | 无（纯计算） |
| `eval_ai_scale.py` | 多尺度视图对比（整图/多尺度/宫格/混合） | `runs/eval_scale.csv` | transformers |
| `eval_trufor_full.py` | TruFor 全量 512 对评测 | `runs/trufor_full.csv` | timm |
| `eval_trufor_scale.py` | TruFor 输入尺度扫描 | `runs/trufor_scale.csv` | timm |
| `eval_batch.py` | 端到端批量评测（混淆矩阵/分来源误报/压缩漂移） | `runs/eval.csv` + 汇总 | timm |

## 工具

| 脚本 | 作用 |
| :-- | :-- |
| `make_samples.py` | 造带已知篡改坐标的测试样本（拼接 / 复制-移动 / AI） |
| `record_demo.py` | 跑一遍真实流程并录制 stdout，供做演示视频 |

## 直接运行即可

每个脚本第一行 `import _bootstrap` 会把仓库根加入 `sys.path`，所以不需要
`pip install -e .`，也不需要设 `PYTHONPATH`：

```bash
python scripts/eval_trufor_full.py
```

需要 `transformers` 的那几个脚本，用 `AIFORENSIC_HF_PY` 指向的解释器跑，
或者直接激活那个虚拟环境。
