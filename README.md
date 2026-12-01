# aiforensic

判别一张图**是不是 AI 生成的**、**有没有被改过**、**改在哪儿**，并输出一份可以被逐项核对的取证报告。

纯 CPU 可跑，单张约 5 秒，不依赖任何在线服务。

> 这是一门数字图像处理课程的结题项目。代码以「能被人接手」为目标组织：配置集中、路径可覆盖、
> 每个实验都有对应脚本可复现。被证伪的探索路线没有删，收在 `legacy/` 里并写了它证明了什么。

---

## 效果

**AI 生成判别**（320 张从未参与训练与调参的样本：AI 生成 150 / 真实照片 170）

| 指标 | 数值 |
| :-- | :-- |
| 样本外 AUC | **0.966** |
| 默认工作点（阈值 0.10）召回 | **86.7%** |
| 同工作点最坏分组误报 | **2.5%** |
| 手机直出原图误报 | 0.0% |

**篡改检测与定位**（CocoGlide 512 对严格配对样本，真图 vs GLIDE 局部重绘，带像素级真值）

| 指标 | 数值 |
| :-- | :-- |
| 判定 AUC | **0.753** |
| 召回 @ 5% 误报 | **30.9%** |
| 命中样本定位 IoU | **0.404**（命中率 72.9%） |

这两组数字不在一个量级，是刻意的：**整幅生成有强统计规律可抓，局部重绘只有几处像素级不一致**。
所以在报告里它们分开呈现，不合成一个总分。

---

## 快速开始

```bash
# 1. 装依赖（TruFor 定位需要 torch + timm）
pip install -r requirements.txt

# 2. 检查数据、权重、解释器是否就位
python cli.py --check

# 3. 跑一张
python cli.py 你的图.jpg
```

输出示例：

```
[分析] photo.jpg   痕迹=  0  篡改= 50  TruFor=0.877  学习型=2%   未发现 AI 生成特征 / 存在编辑痕迹

报告: <repo>/runs/forensic_report.html
```

这一行值得注意：**AI 判别只有 2%（不是生成的），但篡改分 50（被改过）**。
这正是整个工具要解决的问题——真照片被局部重绘时，用「是不是 AI」这一个问题去问，必然问错。

常用参数：

```bash
python cli.py 图.jpg -o runs/报告.html    # 指定输出
python cli.py 图.jpg --no-hf             # 跳过学习型检测器（L0），秒出结果
python cli.py 图.jpg --no-tf             # 跳过 TruFor（L2），不定位但很快
python cli.py --info                     # 打印当前生效的全部路径与阈值
```

---

## 它怎么工作

判断「图是假的」和判断「图被改过」是两件事，证据在图像里的位置完全不同，所以流水线分成四层，
每层回答一个独立问题：

```
输入图片
  │
  ├─ L0  hf_detector   三个开源检测器 → 几何均值        整幅是不是生成的？
  ├─ L1  features      26 维信号特征（频谱/噪声/压缩/通道）  有什么可核对的痕迹？
  ├─ L2  trufor        TruFor 双流像素级分割              改在哪儿、改了多大一块？
  └─ L3  pipeline      复制-移动块匹配                   有没有搬一块过去？
        │
        └→ runs/forensic_report.html    四格：判定 · 证据 · 定位 · 依据
```

几个关键设计决定，都有对应的评测脚本支撑：

**为什么 L0 用三个模型的几何均值，而不是取平均或取最大。**
单个检测器的失效方式不一样：`ateeqq` 敏感但对手机原图误报 22.2%，`swin` 保守，`swinv2` 最强。
几何均值是连乘再开方，任何一个模型接近 0 就能把整体拉低，三个都高才判高。
实测把手机原图的误报从 22.2% 压到 0，同时召回还升了。

**为什么 L1 的手工特征只当证据、不当判据。**
早期用手工特征训分类器，交叉验证 AUC 0.975，但拿手机原图一测 100% 误报、微信真图 97.6% 误报。
做对照实验才发现：**真图只做一次 LANCZOS 放大，AI 判定率就从 8.3% 跳到 91.7%**——
模型学的是「上采样痕迹」，不是「AI 生成」。整段过程和复现脚本收在 [legacy/](legacy/)。

**为什么 TruFor 不放大输入。**
把 256 的样本放大到 384 / 512 / 768 再推理，AUC 从 0.760 → 0.748 → 0.673 → 0.522。
重采样会抹平噪声指纹，等于自己先把证据洗掉。所以按原生分辨率推理，大图只分块、不整体缩放。

**为什么报告只写「疑点等级」。**
分数衡量的是加工痕迹的强度（上采样、重压缩、降噪抹平均会推高），跟「谁做的」没有必然关系。
写成「这就是 AI」是拿不出的结论，所以报告把分数、证据、位置、文字依据一起给，让复核者自己判断。

公式与推导见 [docs/METHOD.md](docs/METHOD.md)，全部实验数据与消融见 [docs/RESULTS.md](docs/RESULTS.md)。

---

## 目录结构

```
aiforensic-tool/
├── cli.py                    # 便捷入口（实现在 aiforensic/cli.py）
├── pyproject.toml
├── requirements.txt          # 核心：numpy / opencv / pillow / torch / timm
├── requirements-hf.txt       # L0 专用环境（transformers，建议独立虚拟环境）
├── configs/
│   └── ai_fuse.json          # 阈值标定结果，开箱可用
├── aiforensic/               # 核心包
│   ├── config.py             # 唯一配置出口：路径、阈值、解释器
│   ├── pipeline.py           # 四层流水线 + HTML 报告渲染
│   ├── features.py           # 26 维信号特征（L1）
│   ├── hf_detector.py        # 单模型打分（L0 的被调用方）
│   ├── fusion.py             # 几何均值融合 + 常驻 worker（--serve）
│   ├── trufor.py             # TruFor 推理封装（L2）
│   └── cli.py                # 命令行实现
├── scripts/                  # 评测与工具
│   ├── eval_ai_models.py     # 多模型横评 + 融合组合搜索
│   ├── eval_ai_scale.py      # 多尺度视图对比
│   ├── eval_single_models.py # 单模型批量打分
│   ├── eval_fusion.py        # 融合 + 阈值标定（产出 configs/ai_fuse.json）
│   ├── eval_trufor_full.py   # TruFor 全量 512 对评测
│   ├── eval_trufor_scale.py  # TruFor 输入尺度扫描
│   ├── eval_batch.py         # 端到端批量评测（混淆矩阵 / 分来源误报）
│   ├── make_samples.py       # 造带已知坐标的测试样本
│   └── record_demo.py        # 录演示用
├── tools/                    # 一次性资源获取（权重、数据集）
│   ├── fetch_trufor_weights.py
│   ├── fetch_hf_models.py
│   ├── fetch_aiart.py
│   ├── unpack_cocoglide.py
│   └── fetch_daxing.py
├── legacy/                   # 被证伪的手工特征路线（见其 README）
├── docs/
│   ├── METHOD.md             # 方法细节与公式
│   ├── RESULTS.md            # 全部实验数据与消融
│   └── LIMITS.md             # 适用边界
├── data/                     # 数据放置说明（实际数据不进版本库）
└── runs/                     # 输出（不进版本库）
```

---

## 数据与权重

仓库**不含**任何模型权重与数据集（合计约 2.6 GB）。默认从仓库的上一级目录读取：

```
<某个目录>/
├── vendor/                   # 权重与数据集
│   ├── TruFor/               # TruFor 源码
│   ├── weights/trufor.pth.tar
│   ├── hf/                   # 三个 HuggingFace 模型
│   ├── CocoGlide/{real,fake,mask}/
│   └── AIArt/
├── samples/eval/             # 自采与抽取的评测样本
└── aiforensic-tool/          # 本仓库
```

放别处也可以，用环境变量指过去：

```bash
set AIFORENSIC_DATA=D:\forensic-data     # Windows
export AIFORENSIC_DATA=/data/forensic    # Linux / macOS
```

获取方式见 [tools/](tools/) 下的脚本与 [data/README.md](data/README.md)。

---

## 复现评测

```bash
# AI 判别：多模型横评 + 融合搜索
python scripts/eval_ai_models.py --models ateeqq,swin,swinv2

# 阈值标定（读上一步的 csv，产出 configs/ai_fuse.json）
python scripts/eval_single_models.py
python scripts/eval_fusion.py

# 篡改定位：全量 512 对（CPU 约 16 分钟）
python scripts/eval_trufor_full.py
```

评测脚本需要能导入包，[scripts/_bootstrap.py](scripts/_bootstrap.py) 已经处理，直接 `python scripts/xxx.py` 即可。

---

## 已知边界

完整的说明见 [docs/LIMITS.md](docs/LIMITS.md)，三条最要紧的：

1. **篡改类型覆盖不全。** 能定量评测的只有语义重绘（整块区域被重画）。
   拼接与复制-移动在 L3 有实现，但缺同规模标注样本，没报指标。
2. **大图有分辨率损失。** 长边超过 1400 会分块推理，块间留重叠区；分块带来的精度损失尚未量化。
3. **TruFor 是非商业研究许可。** 课程与论文可用，对外产品需另换许可或自行训练。

工具的定位是**给人工复核排优先级**，不是自动裁决。定位 IoU 0.40 意味着能圈出大致区域，
还不足以做像素级定案。

---

## 许可

本仓库自有代码为 MIT（见 [LICENSE](LICENSE)）。
第三方模型与数据**不随本仓库分发**，各自遵循其原始许可，**其中 TruFor 为非商业研究许可**——
详见 [NOTICE](NOTICE)。

## 引用

用到本工具时请同时引用其上游工作 TruFor（CVPR 2023），BibTeX 见 [NOTICE 第三节](NOTICE#三引用)。
